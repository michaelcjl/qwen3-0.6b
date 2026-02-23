// Minimal Qwen3-0.6B fp32 CPU inference (batch=1) in a llama2.c/run.c-like style.
// Supports token-id prompt via --tokens "id,id,..." and greedy/temperature/top-p sampling.

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>
#include "tokenizer_bpe.h"

typedef struct {
  int hidden;
  int n_layers;
  int vocab;
  int max_seq;

  int q_heads;
  int kv_heads;
  int head_dim;

  int q_dim;
  int kv_dim;
  int intermediate;

  float rms_eps;
  float rope_theta;
} Config;

typedef struct {
  // token embedding: [vocab, hidden]
  float *token_embedding_table;

  // per-layer weights
  float **rms_att_weight;  // [layers][hidden]
  float **wqkv;            // [layers][q_dim + 2*kv_dim, hidden]
  float **wo;              // [layers][hidden, q_dim]
  float **rms_ffn_weight;  // [layers][hidden]
  float **w1;              // gate: [layers][intermediate, hidden]
  float **w3;              // up:   [layers][intermediate, hidden]
  float **w2;              // down: [layers][hidden, intermediate]

  float *rms_final_weight; // [hidden]
  float *lm_head;          // [vocab, hidden]
} Weights;

typedef struct {
  float *x;     // [hidden]
  float *xb;    // [hidden]
  float *xb2;   // [hidden]
  float *q;     // [q_dim]
  float *k;     // [kv_dim]
  float *v;     // [kv_dim]
  float *att;   // [q_heads * max_seq]
  float *hb;    // [intermediate]
  float *hb2;   // [intermediate]
  float *logits;// [vocab]

  // KV cache: [layers, max_seq, kv_dim]
  float *key_cache;
  float *value_cache;
} RunState;

static void die(const char *msg) {
  fprintf(stderr, "error: %s\n", msg);
  exit(1);
}

static void *xmalloc(size_t n) {
  void *p = malloc(n);
  if (!p) die("out of memory");
  return p;
}

static float silu(float x) {
  return x / (1.0f + expf(-x));
}

static void rmsnorm(float *o, const float *x, const float *w, int n, float eps) {
  double ss = 0.0;
  for (int i = 0; i < n; i++) {
    double v = x[i];
    ss += v * v;
  }
  float inv_rms = 1.0f / sqrtf((float)(ss / n) + eps);
  for (int i = 0; i < n; i++) o[i] = w[i] * (x[i] * inv_rms);
}

// o[m] = W[m,n] * x[n] ; W is row-major [m,n]
static void matmul(float *o, const float *w, const float *x, int m, int n) {
  for (int i = 0; i < m; i++) {
    const float *wi = w + (size_t)i * n;
    double sum = 0.0;
    for (int j = 0; j < n; j++) sum += (double)wi[j] * x[j];
    o[i] = (float)sum;
  }
}

static void softmax(float *x, int n) {
  float maxv = x[0];
  for (int i = 1; i < n; i++) if (x[i] > maxv) maxv = x[i];
  double sum = 0.0;
  for (int i = 0; i < n; i++) {
    x[i] = expf(x[i] - maxv);
    sum += x[i];
  }
  float inv = 1.0f / (float)sum;
  for (int i = 0; i < n; i++) x[i] *= inv;
}

static void rope_rotate(float *v, int head_dim, int pos, float theta) {
  // Standard RoPE on full head_dim. v is [head_dim], rotating pairs (0,1), (2,3)...
  // freq_i = 1 / theta^(2i/head_dim)
  for (int i = 0; i < head_dim; i += 2) {
    int idx = i / 2;
    float exponent = (float)(2.0 * idx) / (float)head_dim;
    float freq = powf(theta, -exponent);
    float ang = freq * (float)pos;
    float c = cosf(ang);
    float s = sinf(ang);
    float v0 = v[i];
    float v1 = v[i + 1];
    v[i] = v0 * c - v1 * s;
    v[i + 1] = v0 * s + v1 * c;
  }
}

static uint64_t read_u64(FILE *f) {
  uint64_t v;
  if (fread(&v, sizeof(v), 1, f) != 1) die("failed to read u64");
  return v;
}

static void read_exact(FILE *f, void *buf, size_t n) {
  if (fread(buf, 1, n, f) != n) die("failed to read file");
}

static void load_model(const char *path, Config *cfg, Weights *w, FILE **f_out) {
  FILE *f = fopen(path, "rb");
  if (!f) die("failed to open model bin");

  // Header must match convert script packing: <Qiiiiiiiiiiiff
  uint64_t magic;
  read_exact(f, &magic, sizeof(magic));
  if (magic != 0x716F776E3362696EULL) die("bad magic");

  int32_t version;
  read_exact(f, &version, sizeof(version));
  if (version != 1) die("bad version");

  int32_t hidden, n_layers, vocab, max_seq;
  int32_t q_heads, kv_heads, head_dim;
  int32_t q_dim, kv_dim, intermediate;
  float rms_eps, rope_theta;

  read_exact(f, &hidden, sizeof(hidden));
  read_exact(f, &n_layers, sizeof(n_layers));
  read_exact(f, &vocab, sizeof(vocab));
  read_exact(f, &max_seq, sizeof(max_seq));

  read_exact(f, &q_heads, sizeof(q_heads));
  read_exact(f, &kv_heads, sizeof(kv_heads));
  read_exact(f, &head_dim, sizeof(head_dim));

  read_exact(f, &q_dim, sizeof(q_dim));
  read_exact(f, &kv_dim, sizeof(kv_dim));
  read_exact(f, &intermediate, sizeof(intermediate));

  read_exact(f, &rms_eps, sizeof(rms_eps));
  read_exact(f, &rope_theta, sizeof(rope_theta));

  cfg->hidden = hidden;
  cfg->n_layers = n_layers;
  cfg->vocab = vocab;
  cfg->max_seq = max_seq;
  cfg->q_heads = q_heads;
  cfg->kv_heads = kv_heads;
  cfg->head_dim = head_dim;
  cfg->q_dim = q_dim;
  cfg->kv_dim = kv_dim;
  cfg->intermediate = intermediate;
  cfg->rms_eps = rms_eps;
  cfg->rope_theta = rope_theta;

  // Allocate pointer tables
  w->rms_att_weight = (float **)xmalloc((size_t)n_layers * sizeof(float *));
  w->wqkv = (float **)xmalloc((size_t)n_layers * sizeof(float *));
  w->wo = (float **)xmalloc((size_t)n_layers * sizeof(float *));
  w->rms_ffn_weight = (float **)xmalloc((size_t)n_layers * sizeof(float *));
  w->w1 = (float **)xmalloc((size_t)n_layers * sizeof(float *));
  w->w3 = (float **)xmalloc((size_t)n_layers * sizeof(float *));
  w->w2 = (float **)xmalloc((size_t)n_layers * sizeof(float *));

  // Read weights into one big buffer? For simplicity: read per tensor into malloc'ed blocks.
  // (llama2.c uses mmap for speed; you can switch later.)
  size_t n;

  n = (size_t)vocab * hidden;
  w->token_embedding_table = (float *)xmalloc(n * sizeof(float));
  read_exact(f, w->token_embedding_table, n * sizeof(float));

  for (int l = 0; l < n_layers; l++) {
    n = (size_t)hidden;
    w->rms_att_weight[l] = (float *)xmalloc(n * sizeof(float));
    read_exact(f, w->rms_att_weight[l], n * sizeof(float));

    n = (size_t)(q_dim + 2 * kv_dim) * hidden;
    w->wqkv[l] = (float *)xmalloc(n * sizeof(float));
    read_exact(f, w->wqkv[l], n * sizeof(float));

    n = (size_t)hidden * q_dim;
    w->wo[l] = (float *)xmalloc(n * sizeof(float));
    read_exact(f, w->wo[l], n * sizeof(float));

    n = (size_t)hidden;
    w->rms_ffn_weight[l] = (float *)xmalloc(n * sizeof(float));
    read_exact(f, w->rms_ffn_weight[l], n * sizeof(float));

    n = (size_t)intermediate * hidden;
    w->w1[l] = (float *)xmalloc(n * sizeof(float));
    read_exact(f, w->w1[l], n * sizeof(float));

    w->w3[l] = (float *)xmalloc(n * sizeof(float));
    read_exact(f, w->w3[l], n * sizeof(float));

    n = (size_t)hidden * intermediate;
    w->w2[l] = (float *)xmalloc(n * sizeof(float));
    read_exact(f, w->w2[l], n * sizeof(float));
  }

  n = (size_t)hidden;
  w->rms_final_weight = (float *)xmalloc(n * sizeof(float));
  read_exact(f, w->rms_final_weight, n * sizeof(float));

  n = (size_t)vocab * hidden;
  w->lm_head = (float *)xmalloc(n * sizeof(float));
  read_exact(f, w->lm_head, n * sizeof(float));

  if (f_out) *f_out = f;
  else fclose(f);
}

static void build_state(RunState *s, const Config *p) {
  s->x = (float *)xmalloc((size_t)p->hidden * sizeof(float));
  s->xb = (float *)xmalloc((size_t)p->hidden * sizeof(float));
  s->xb2 = (float *)xmalloc((size_t)p->hidden * sizeof(float));

  s->q = (float *)xmalloc((size_t)p->q_dim * sizeof(float));
  s->k = (float *)xmalloc((size_t)p->kv_dim * sizeof(float));
  s->v = (float *)xmalloc((size_t)p->kv_dim * sizeof(float));

  s->att = (float *)xmalloc((size_t)p->q_heads * p->max_seq * sizeof(float));
  s->hb = (float *)xmalloc((size_t)p->intermediate * sizeof(float));
  s->hb2 = (float *)xmalloc((size_t)p->intermediate * sizeof(float));
  s->logits = (float *)xmalloc((size_t)p->vocab * sizeof(float));

  size_t kv_cache_elems = (size_t)p->n_layers * p->max_seq * p->kv_dim;
  s->key_cache = (float *)xmalloc(kv_cache_elems * sizeof(float));
  s->value_cache = (float *)xmalloc(kv_cache_elems * sizeof(float));
  memset(s->key_cache, 0, kv_cache_elems * sizeof(float));
  memset(s->value_cache, 0, kv_cache_elems * sizeof(float));
}

static inline float *key_cache_at(RunState *s, const Config *p, int layer, int pos) {
  return s->key_cache + ((size_t)layer * p->max_seq + (size_t)pos) * p->kv_dim;
}
static inline float *value_cache_at(RunState *s, const Config *p, int layer, int pos) {
  return s->value_cache + ((size_t)layer * p->max_seq + (size_t)pos) * p->kv_dim;
}

static void forward(const Config *p, const Weights *w, RunState *s, int token, int pos) {
  // x = embed[token]
  memcpy(s->x, w->token_embedding_table + (size_t)token * p->hidden, (size_t)p->hidden * sizeof(float));

  int q_per_kv = p->q_heads / p->kv_heads; // 2 for this model

  for (int l = 0; l < p->n_layers; l++) {
    // attention rmsnorm
    rmsnorm(s->xb, s->x, w->rms_att_weight[l], p->hidden, p->rms_eps);

    // qkv = Wqkv * xb
    // Wqkv: [q_dim + 2*kv_dim, hidden]
    int qkv_dim = p->q_dim + 2 * p->kv_dim;
    // reuse buffers: q in s->q, k in s->k, v in s->v by slicing output
    // We'll compute into a temp contiguous buffer to keep matmul simple.
    float *qkv = (float *)alloca((size_t)qkv_dim * sizeof(float));
    matmul(qkv, w->wqkv[l], s->xb, qkv_dim, p->hidden);

    memcpy(s->q, qkv, (size_t)p->q_dim * sizeof(float));
    memcpy(s->k, qkv + p->q_dim, (size_t)p->kv_dim * sizeof(float));
    memcpy(s->v, qkv + p->q_dim + p->kv_dim, (size_t)p->kv_dim * sizeof(float));

    // RoPE on q and k
    for (int h = 0; h < p->q_heads; h++) {
      rope_rotate(s->q + (size_t)h * p->head_dim, p->head_dim, pos, p->rope_theta);
    }
    for (int h = 0; h < p->kv_heads; h++) {
      rope_rotate(s->k + (size_t)h * p->head_dim, p->head_dim, pos, p->rope_theta);
    }

    // write k,v into cache
    float *kcache = key_cache_at(s, p, l, pos);
    float *vcache = value_cache_at(s, p, l, pos);
    memcpy(kcache, s->k, (size_t)p->kv_dim * sizeof(float));
    memcpy(vcache, s->v, (size_t)p->kv_dim * sizeof(float));

    // attention: compute output per q head, concat -> [q_dim] in qkv buffer reuse
    float *att_out = qkv; // size q_dim
    memset(att_out, 0, (size_t)p->q_dim * sizeof(float));

    for (int h = 0; h < p->q_heads; h++) {
      int kvh = h / q_per_kv;
      const float *qh = s->q + (size_t)h * p->head_dim;

      float *att_scores = s->att + (size_t)h * p->max_seq;
      for (int t = 0; t <= pos; t++) {
        const float *kct = key_cache_at(s, p, l, t) + (size_t)kvh * p->head_dim;
        double score = 0.0;
        for (int i = 0; i < p->head_dim; i++) score += (double)qh[i] * kct[i];
        att_scores[t] = (float)(score / sqrt((double)p->head_dim));
      }
      softmax(att_scores, pos + 1);

      float *out_h = att_out + (size_t)h * p->head_dim;
      for (int t = 0; t <= pos; t++) {
        const float *vct = value_cache_at(s, p, l, t) + (size_t)kvh * p->head_dim;
        float a = att_scores[t];
        for (int i = 0; i < p->head_dim; i++) out_h[i] += a * vct[i];
      }
    }

    // project back: xb2 = Wo * att_out
    matmul(s->xb2, w->wo[l], att_out, p->hidden, p->q_dim);

    // residual
    for (int i = 0; i < p->hidden; i++) s->x[i] += s->xb2[i];

    // ffn rmsnorm
    rmsnorm(s->xb, s->x, w->rms_ffn_weight[l], p->hidden, p->rms_eps);

    // gate = W1*xb ; up = W3*xb
    matmul(s->hb, w->w1[l], s->xb, p->intermediate, p->hidden);
    matmul(s->hb2, w->w3[l], s->xb, p->intermediate, p->hidden);

    // swiGLU: silu(gate) * up
    for (int i = 0; i < p->intermediate; i++) s->hb[i] = silu(s->hb[i]) * s->hb2[i];

    // down proj: xb2 = W2 * hb
    matmul(s->xb2, w->w2[l], s->hb, p->hidden, p->intermediate);

    // residual
    for (int i = 0; i < p->hidden; i++) s->x[i] += s->xb2[i];
  }

  // final norm
  rmsnorm(s->x, s->x, w->rms_final_weight, p->hidden, p->rms_eps);

  // logits = lm_head * x  ; lm_head [vocab, hidden]
  matmul(s->logits, w->lm_head, s->x, p->vocab, p->hidden);
}

static uint32_t rng_u32(uint64_t *state) {
  // xorshift64*
  uint64_t x = *state;
  x ^= x >> 12;
  x ^= x << 25;
  x ^= x >> 27;
  *state = x;
  return (uint32_t)((x * 0x2545F4914F6CDD1DULL) >> 32);
}

static float rng_f32(uint64_t *state) {
  return (rng_u32(state) / 4294967296.0f);
}

typedef struct {
  int id;
  float p;
} ProbIndex;

static int cmp_prob_desc(const void *a, const void *b) {
  const ProbIndex *pa = (const ProbIndex *)a;
  const ProbIndex *pb = (const ProbIndex *)b;
  // sort descending by p
  if (pa->p < pb->p) return 1;
  if (pa->p > pb->p) return -1;
  return 0;
}

// temperature > 0
// top_p in (0,1], top_k >= 0 (0 means disabled)
static int sample_top_p_top_k(const float *logits, int n, float temperature, float top_p, int top_k, uint64_t *rng) {
  if (!(top_p > 0.0f && top_p <= 1.0f)) top_p = 1.0f;
  if (top_k < 0) top_k = 0;
  if (top_k > n) top_k = n;

  float inv_temp = 1.0f / temperature;

  // Find max logit for numerical stability
  float maxv = -FLT_MAX;
  for (int i = 0; i < n; i++) {
    float v = logits[i] * inv_temp;
    if (v > maxv) maxv = v;
  }

  // Build (id, unnormalized_prob)
  ProbIndex *arr = (ProbIndex *)xmalloc((size_t)n * sizeof(ProbIndex));
  double sum = 0.0;
  for (int i = 0; i < n; i++) {
    float p = expf(logits[i] * inv_temp - maxv);
    arr[i].id = i;
    arr[i].p = p;
    sum += p;
  }
  float inv_sum = 1.0f / (float)sum;
  for (int i = 0; i < n; i++) arr[i].p *= inv_sum;

  // Sort descending by prob
  qsort(arr, (size_t)n, sizeof(ProbIndex), cmp_prob_desc);

  // Apply top-k (optional)
  int limit = n;
  if (top_k > 0 && top_k < limit) limit = top_k;

  // Apply top-p: take smallest prefix with cumulative mass >= top_p
  float cumsum = 0.0f;
  int cutoff = 0;
  for (int i = 0; i < limit; i++) {
    cumsum += arr[i].p;
    cutoff = i + 1;
    if (cumsum >= top_p) break;
  }
  if (cutoff < 1) cutoff = 1;

  // Sample from the truncated distribution (renormalize implicitly)
  float r = rng_f32(rng) * cumsum;
  float acc = 0.0f;
  int out = arr[0].id;
  for (int i = 0; i < cutoff; i++) {
    acc += arr[i].p;
    if (r <= acc) { out = arr[i].id; break; }
  }

  free(arr);
  return out;
}

static int argmax(const float *x, int n) {
  int mi = 0;
  float mv = x[0];
  for (int i = 1; i < n; i++) if (x[i] > mv) { mv = x[i]; mi = i; }
  return mi;
}

static int *parse_tokens(const char *s, int *out_n) {
  int cap = 128, n = 0;
  int *toks = (int *)xmalloc((size_t)cap * sizeof(int));
  const char *p = s;
  while (*p) {
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == ',') p++;
    if (!*p) break;
    char *end = NULL;
    long v = strtol(p, &end, 10);
    if (end == p) die("bad --tokens format");
    if (n == cap) { cap *= 2; toks = (int *)realloc(toks, (size_t)cap * sizeof(int)); }
    toks[n++] = (int)v;
    p = end;
  }
  *out_n = n;
  return toks;
}

int main(int argc, char **argv) {
  const char *model_path = NULL;
  const char *tokens_str = NULL;
  const char *prompt_text = NULL;
  const char *tok_path = "tokenizer.json";
  int add_bos = 0;
  int print_ids = 0;

  int steps = 32;
  float temperature = 0.0f; // default greedy
  float top_p = 0.9f;
  int top_k = 0;

  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "-m") && i + 1 < argc) model_path = argv[++i];
    else if (!strcmp(argv[i], "--tokens") && i + 1 < argc) tokens_str = argv[++i];
    else if ((!strcmp(argv[i], "-p") || !strcmp(argv[i], "--prompt")) && i + 1 < argc) prompt_text = argv[++i];
    else if (!strcmp(argv[i], "--tok") && i + 1 < argc) tok_path = argv[++i];
    else if (!strcmp(argv[i], "--add_bos")) add_bos = 1;
    else if (!strcmp(argv[i], "--print_ids")) print_ids = 1;
    else if (!strcmp(argv[i], "-n") && i + 1 < argc) steps = atoi(argv[++i]);
    else if (!strcmp(argv[i], "-t") && i + 1 < argc) temperature = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--top_p") && i + 1 < argc) top_p = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--top_k") && i + 1 < argc) top_k = atoi(argv[++i]);
    else {
      fprintf(stderr,
              "usage:\n"
              "  %s -m qwen3.bin -p \"text\" [-n 64 -t 0.8 --top_p 0.95 --top_k 50] [--tok tokenizer.json] [--add_bos] [--print_ids]\n"
              "  %s -m qwen3.bin --tokens \"151643,123,...\" -n 64 [-t 0.8 --top_p 0.95 --top_k 50] [--print_ids]\n",
              argv[0], argv[0]);
      return 2;
    }
  }

  if (!model_path) die("missing -m");
  if ((tokens_str != NULL) == (prompt_text != NULL)) die("provide exactly one of --tokens or -p/--prompt");

  // Qwen3 special ids from your generation_config.json
  const int BOS_ID = 151643;
  const int EOS0_ID = 151645;
  const int EOS1_ID = 151643;

  Config cfg;
  Weights w;
  load_model(model_path, &cfg, &w, NULL);

  RunState st;
  build_state(&st, &cfg);

  int n_prompt = 0;
  int *prompt = NULL;

  Tokenizer *tok = NULL;
  if (prompt_text) {
    tok = tokenizer_load(tok_path);
    prompt = tokenizer_encode(tok, prompt_text, &n_prompt);

    if (add_bos) {
      int *p2 = (int *)xmalloc((size_t)(n_prompt + 1) * sizeof(int));
      p2[0] = BOS_ID;
      memcpy(p2 + 1, prompt, (size_t)n_prompt * sizeof(int));
      free(prompt);
      prompt = p2;
      n_prompt += 1;
    }
  } else {
    prompt = parse_tokens(tokens_str, &n_prompt);
  }

  if (n_prompt < 1) die("empty prompt");
  if (n_prompt > cfg.max_seq) die("prompt too long for max_seq");

  // validate prompt token ids
  for (int i = 0; i < n_prompt; i++) {
    if (prompt[i] < 0 || prompt[i] >= cfg.vocab) die("prompt token id out of range for model vocab");
  }

  // prefill
  for (int i = 0; i < n_prompt; i++) {
    forward(&cfg, &w, &st, prompt[i], i);
  }

  int pos = n_prompt - 1;
  uint64_t rng = 88172645463325252ULL;

  // decode next tokens
  for (int i = 0; i < steps; i++) {
    int next;
    if (temperature <= 0.0f) next = argmax(st.logits, cfg.vocab);
    else next = sample_top_p_top_k(st.logits, cfg.vocab, temperature, top_p, top_k, &rng);

    pos++;
    if (pos >= cfg.max_seq) break;

    if (next < 0 || next >= cfg.vocab) die("sampled token id out of range for model vocab");

    if (print_ids) fprintf(stderr, "%d%s", next, (i + 1 == steps) ? "\n" : ",");

    // stop on EOS if within vocab
    if (next == EOS0_ID || next == EOS1_ID) break;

    if (tok) {
      char *s = tokenizer_decode(tok, &next, 1);
      fputs(s, stdout);
      fflush(stdout);
      free(s);
    } else {
      // if user provided ids directly and no tokenizer, keep old id stream as a fallback
      printf("%d%s", next, (i + 1 == steps) ? "\n" : ",");
      fflush(stdout);
    }

    forward(&cfg, &w, &st, next, pos);
  }

  if (tok) tokenizer_free(tok);
  free(prompt);
  return 0;
}
