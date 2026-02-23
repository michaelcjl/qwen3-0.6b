// Minimal ByteLevel + BPE tokenizer loader/encoder/decoder for HF tokenizer.json.
// "Works-first" implementation: no regex pre-tokenization; BPE applied on full byte stream.
//
// This matches GPT-2 byte encoder/decoder mapping, which is what most ByteLevel BPE tokenizers use.

#include "tokenizer_bpe.h"

#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  char *s;   // owned NUL-terminated
  int id;
} VocabItem;

typedef struct {
  char *a;
  char *b;
  int rank;
} MergeRule;

struct Tokenizer {
  VocabItem *vocab; // sorted by s for lookup
  int vocab_n;

  MergeRule *merges;
  int merges_n;

  // byte <-> unicode char mapping (GPT-2)
  unsigned short byte_to_u16[256]; // codepoint (<= 0x0100-ish) stored in 16-bit
  int u16_to_byte[256];            // inverse for codepoints we emit, -1 otherwise
};

static void *xmalloc(size_t n) {
  void *p = malloc(n);
  if (!p) {
    fprintf(stderr, "error: out of memory\n");
    exit(1);
  }
  return p;
}

static char *xstrdup(const char *s) {
  size_t n = strlen(s);
  char *p = (char *)xmalloc(n + 1);
  memcpy(p, s, n + 1);
  return p;
}

static int cmp_vocab_item(const void *a, const void *b) {
  const VocabItem *va = (const VocabItem *)a;
  const VocabItem *vb = (const VocabItem *)b;
  return strcmp(va->s, vb->s);
}

static int vocab_lookup(const Tokenizer *t, const char *s) {
  VocabItem key;
  key.s = (char *)s;
  VocabItem *hit = (VocabItem *)bsearch(&key, t->vocab, (size_t)t->vocab_n, sizeof(VocabItem), cmp_vocab_item);
  return hit ? hit->id : -1;
}

static int cmp_merge_rule(const void *a, const void *b) {
  const MergeRule *ma = (const MergeRule *)a;
  const MergeRule *mb = (const MergeRule *)b;
  int c = strcmp(ma->a, mb->a);
  if (c) return c;
  return strcmp(ma->b, mb->b);
}

static int merge_rank(const Tokenizer *t, const char *a, const char *b) {
  MergeRule key;
  key.a = (char *)a;
  key.b = (char *)b;
  MergeRule *hit = (MergeRule *)bsearch(&key, t->merges, (size_t)t->merges_n, sizeof(MergeRule), cmp_merge_rule);
  return hit ? hit->rank : -1;
}

// --- GPT-2 byte encoder mapping ---
// bytes in [33..126] + [161..172] + [174..255] map to same codepoint,
// remaining bytes map to 256..(256+N) sequentially.
static void init_byte_encoder(Tokenizer *t) {
  for (int i = 0; i < 256; i++) {
    t->byte_to_u16[i] = 0;
    t->u16_to_byte[i] = -1;
  }

  int n = 0;
  int bs[256];
  for (int i = 0; i < 256; i++) bs[i] = 0;

  for (int b = 33; b <= 126; b++) bs[b] = 1;
  for (int b = 161; b <= 172; b++) bs[b] = 1;
  for (int b = 174; b <= 255; b++) bs[b] = 1;

  // Collect "good bytes"
  unsigned short cs[256];
  for (int b = 0; b < 256; b++) {
    if (bs[b]) cs[n++] = (unsigned short)b;
  }

  // Fill the rest with 256+n
  int m = 0;
  unsigned short map[256];
  for (int b = 0; b < 256; b++) {
    if (bs[b]) map[b] = (unsigned short)b;
    else map[b] = (unsigned short)(256 + m++);
  }

  for (int b = 0; b < 256; b++) {
    t->byte_to_u16[b] = map[b];
  }

  // Build inverse for the codepoints we generate (all fit in < 512)
  for (int b = 0; b < 256; b++) {
    unsigned short cp = t->byte_to_u16[b];
    if (cp < 256) t->u16_to_byte[cp] = b;
  }
  // For cp >= 256, they also fit in [256..(256+m-1)] but we store inverse in a sparse way:
  // we'll decode those by scanning byte_to_u16 (cheap for 256) when needed.
}

static int u16_to_byte_slow(const Tokenizer *t, unsigned short cp) {
  if (cp < 256 && t->u16_to_byte[cp] >= 0) return t->u16_to_byte[cp];
  for (int b = 0; b < 256; b++) if (t->byte_to_u16[b] == cp) return b;
  return -1;
}

// --- tiny JSON helpers (not a full JSON parser) ---
static void skip_ws(const char **p) {
  while (**p && (**p == ' ' || **p == '\n' || **p == '\r' || **p == '\t')) (*p)++;
}

static void expect_char(const char **p, char c) {
  skip_ws(p);
  if (**p != c) {
    fprintf(stderr, "error: tokenizer.json parse error (expected '%c')\n", c);
    exit(1);
  }
  (*p)++;
}

static char *parse_json_string(const char **p) {
  skip_ws(p);
  if (**p != '"') {
    fprintf(stderr, "error: tokenizer.json parse error (expected string)\n");
    exit(1);
  }
  (*p)++; // skip "
  // We only need to handle escapes: \" \\ \n \r \t \b \f and \uXXXX (BMP)
  size_t cap = 64, n = 0;
  char *out = (char *)xmalloc(cap);
  while (**p && **p != '"') {
    unsigned char ch = (unsigned char)**p;
    if (ch == '\\') {
      (*p)++;
      unsigned char e = (unsigned char)**p;
      if (!e) break;
      if (e == '"' || e == '\\' || e == '/') {
        ch = e;
        (*p)++;
      } else if (e == 'n') {
        ch = '\n'; (*p)++;
      } else if (e == 'r') {
        ch = '\r'; (*p)++;
      } else if (e == 't') {
        ch = '\t'; (*p)++;
      } else if (e == 'b') {
        ch = '\b'; (*p)++;
      } else if (e == 'f') {
        ch = '\f'; (*p)++;
      } else if (e == 'u') {
        (*p)++;
        unsigned int code = 0;
        for (int i = 0; i < 4; i++) {
          unsigned char h = (unsigned char)**p;
          if (!isxdigit(h)) {
            fprintf(stderr, "error: tokenizer.json parse error (bad \\uXXXX)\n");
            exit(1);
          }
          code <<= 4;
          if (h >= '0' && h <= '9') code |= (h - '0');
          else if (h >= 'a' && h <= 'f') code |= (h - 'a' + 10);
          else if (h >= 'A' && h <= 'F') code |= (h - 'A' + 10);
          (*p)++;
        }
        // encode as UTF-8
        char tmp[4];
        int tn = 0;
        if (code <= 0x7F) tmp[tn++] = (char)code;
        else if (code <= 0x7FF) {
          tmp[tn++] = (char)(0xC0 | (code >> 6));
          tmp[tn++] = (char)(0x80 | (code & 0x3F));
        } else {
          tmp[tn++] = (char)(0xE0 | (code >> 12));
          tmp[tn++] = (char)(0x80 | ((code >> 6) & 0x3F));
          tmp[tn++] = (char)(0x80 | (code & 0x3F));
        }
        for (int i = 0; i < tn; i++) {
          if (n + 1 >= cap) { cap *= 2; out = (char *)realloc(out, cap); }
          out[n++] = tmp[i];
        }
        continue;
      } else {
        fprintf(stderr, "error: tokenizer.json parse error (unsupported escape)\n");
        exit(1);
      }
      if (n + 1 >= cap) { cap *= 2; out = (char *)realloc(out, cap); }
      out[n++] = (char)ch;
      continue;
    }
    if (n + 1 >= cap) { cap *= 2; out = (char *)realloc(out, cap); }
    out[n++] = (char)ch;
    (*p)++;
  }
  if (**p != '"') {
    fprintf(stderr, "error: tokenizer.json parse error (unterminated string)\n");
    exit(1);
  }
  (*p)++; // skip closing "
  out[n] = 0;
  return out;
}

static long parse_json_int(const char **p) {
  skip_ws(p);
  char *end = NULL;
  long v = strtol(*p, &end, 10);
  if (end == *p) {
    fprintf(stderr, "error: tokenizer.json parse error (expected int)\n");
    exit(1);
  }
  *p = end;
  return v;
}

static void skip_json_value(const char **p);

// Skip an object or array; for our limited parsing we just need to skip unknown fields.
static void skip_json_object(const char **p) {
  expect_char(p, '{');
  skip_ws(p);
  if (**p == '}') { (*p)++; return; }
  for (;;) {
    char *k = parse_json_string(p);
    free(k);
    expect_char(p, ':');
    skip_json_value(p);
    skip_ws(p);
    if (**p == ',') { (*p)++; continue; }
    if (**p == '}') { (*p)++; break; }
    fprintf(stderr, "error: tokenizer.json parse error (object)\n");
    exit(1);
  }
}

static void skip_json_array(const char **p) {
  expect_char(p, '[');
  skip_ws(p);
  if (**p == ']') { (*p)++; return; }
  for (;;) {
    skip_json_value(p);
    skip_ws(p);
    if (**p == ',') { (*p)++; continue; }
    if (**p == ']') { (*p)++; break; }
    fprintf(stderr, "error: tokenizer.json parse error (array)\n");
    exit(1);
  }
}

static void skip_json_value(const char **p) {
  skip_ws(p);
  if (**p == '"') { char *s = parse_json_string(p); free(s); return; }
  if (**p == '{') { skip_json_object(p); return; }
  if (**p == '[') { skip_json_array(p); return; }
  if (**p == '-' || (**p >= '0' && **p <= '9')) { (void)parse_json_int(p); return; }
  // true/false/null
  if (!strncmp(*p, "true", 4)) { *p += 4; return; }
  if (!strncmp(*p, "false", 5)) { *p += 5; return; }
  if (!strncmp(*p, "null", 4)) { *p += 4; return; }
  fprintf(stderr, "error: tokenizer.json parse error (value)\n");
  exit(1);
}

static char *read_whole_file(const char *path, size_t *out_n) {
  FILE *f = fopen(path, "rb");
  if (!f) {
    fprintf(stderr, "error: failed to open %s\n", path);
    exit(1);
  }
  fseek(f, 0, SEEK_END);
  long n = ftell(f);
  fseek(f, 0, SEEK_SET);
  if (n < 0) {
    fprintf(stderr, "error: failed to size %s\n", path);
    exit(1);
  }
  char *buf = (char *)xmalloc((size_t)n + 1);
  size_t got = fread(buf, 1, (size_t)n, f);
  fclose(f);
  if (got != (size_t)n) {
    fprintf(stderr, "error: failed to read %s\n", path);
    exit(1);
  }
  buf[n] = 0;
  if (out_n) *out_n = (size_t)n;
  return buf;
}

static void parse_model_vocab_and_merges(const char *json, Tokenizer *t) {
  // Walk down to: { "model": { "vocab": {...}, "merges": [...] } }
  const char *p = json;
  skip_ws(&p);
  expect_char(&p, '{');

  int in_model = 0;
  for (;;) {
    skip_ws(&p);
    if (*p == '}') { p++; break; }
    char *k = parse_json_string(&p);
    expect_char(&p, ':');

    if (!strcmp(k, "model")) {
      // parse model object, extracting vocab+merges
      expect_char(&p, '{');
      in_model = 1;
      for (;;) {
        skip_ws(&p);
        if (*p == '}') { p++; break; }
        char *mk = parse_json_string(&p);
        expect_char(&p, ':');

        if (!strcmp(mk, "vocab")) {
          // vocab object: "token": id
          expect_char(&p, '{');
          int cap = 1024;
          t->vocab = (VocabItem *)xmalloc((size_t)cap * sizeof(VocabItem));
          t->vocab_n = 0;

          skip_ws(&p);
          if (*p == '}') { p++; }
          else {
            for (;;) {
              char *tok = parse_json_string(&p);
              expect_char(&p, ':');
              long id = parse_json_int(&p);

              if (t->vocab_n == cap) {
                cap *= 2;
                t->vocab = (VocabItem *)realloc(t->vocab, (size_t)cap * sizeof(VocabItem));
              }
              t->vocab[t->vocab_n].s = tok;
              t->vocab[t->vocab_n].id = (int)id;
              t->vocab_n++;

              skip_ws(&p);
              if (*p == ',') { p++; continue; }
              if (*p == '}') { p++; break; }
              fprintf(stderr, "error: tokenizer.json parse error (vocab object)\n");
              exit(1);
            }
          }
        } else if (!strcmp(mk, "merges")) {
          // merges array: ["a b", ...]
          expect_char(&p, '[');
          int cap = 1024;
          t->merges = (MergeRule *)xmalloc((size_t)cap * sizeof(MergeRule));
          t->merges_n = 0;

          skip_ws(&p);
          if (*p == ']') { p++; }
          else {
            for (;;) {
              char *ms = parse_json_string(&p);
              // split by single space into a and b
              char *sp = strchr(ms, ' ');
              if (!sp) {
                fprintf(stderr, "error: bad merge entry\n");
                exit(1);
              }
              *sp = 0;
              char *a = xstrdup(ms);
              char *b = xstrdup(sp + 1);
              free(ms);

              if (t->merges_n == cap) {
                cap *= 2;
                t->merges = (MergeRule *)realloc(t->merges, (size_t)cap * sizeof(MergeRule));
              }
              t->merges[t->merges_n].a = a;
              t->merges[t->merges_n].b = b;
              t->merges[t->merges_n].rank = t->merges_n; // original order = rank
              t->merges_n++;

              skip_ws(&p);
              if (*p == ',') { p++; continue; }
              if (*p == ']') { p++; break; }
              fprintf(stderr, "error: tokenizer.json parse error (merges array)\n");
              exit(1);
            }
          }
        } else {
          skip_json_value(&p);
        }

        free(mk);
        skip_ws(&p);
        if (*p == ',') { p++; continue; }
        if (*p == '}') { p++; break; }
        fprintf(stderr, "error: tokenizer.json parse error (model object)\n");
        exit(1);
      }
    } else {
      skip_json_value(&p);
    }

    free(k);
    skip_ws(&p);
    if (*p == ',') { p++; continue; }
    if (*p == '}') { p++; break; }
    fprintf(stderr, "error: tokenizer.json parse error (root object)\n");
    exit(1);
  }

  if (!in_model || !t->vocab || !t->merges) {
    fprintf(stderr, "error: tokenizer.json missing model.vocab or model.merges\n");
    exit(1);
  }

  qsort(t->vocab, (size_t)t->vocab_n, sizeof(VocabItem), cmp_vocab_item);
  qsort(t->merges, (size_t)t->merges_n, sizeof(MergeRule), cmp_merge_rule);
}

Tokenizer *tokenizer_load(const char *tokenizer_json_path) {
  Tokenizer *t = (Tokenizer *)xmalloc(sizeof(Tokenizer));
  memset(t, 0, sizeof(*t));
  init_byte_encoder(t);

  size_t n = 0;
  char *json = read_whole_file(tokenizer_json_path, &n);
  parse_model_vocab_and_merges(json, t);
  free(json);
  return t;
}

void tokenizer_free(Tokenizer *t) {
  if (!t) return;
  for (int i = 0; i < t->vocab_n; i++) free(t->vocab[i].s);
  free(t->vocab);
  for (int i = 0; i < t->merges_n; i++) {
    free(t->merges[i].a);
    free(t->merges[i].b);
  }
  free(t->merges);
  free(t);
}

typedef struct {
  char **items;
  int n;
  int cap;
} StrVec;

static void sv_push(StrVec *v, char *s) {
  if (v->n == v->cap) {
    v->cap = v->cap ? v->cap * 2 : 64;
    v->items = (char **)realloc(v->items, (size_t)v->cap * sizeof(char *));
  }
  v->items[v->n++] = s;
}

static void sv_free(StrVec *v) {
  for (int i = 0; i < v->n; i++) free(v->items[i]);
  free(v->items);
  v->items = NULL; v->n = v->cap = 0;
}

static char *str_join2(const char *a, const char *b) {
  size_t na = strlen(a), nb = strlen(b);
  char *out = (char *)xmalloc(na + nb + 1);
  memcpy(out, a, na);
  memcpy(out + na, b, nb + 1);
  return out;
}

// Apply BPE merges on a vector of "symbols" (strings).
static void bpe_apply(const Tokenizer *t, StrVec *syms) {
  if (syms->n <= 1) return;

  for (;;) {
    int best_i = -1;
    int best_rank = -1;

    for (int i = 0; i + 1 < syms->n; i++) {
      int r = merge_rank(t, syms->items[i], syms->items[i + 1]);
      if (r >= 0 && (best_rank < 0 || r < best_rank)) {
        best_rank = r;
        best_i = i;
      }
    }

    if (best_i < 0) break;

    char *merged = str_join2(syms->items[best_i], syms->items[best_i + 1]);
    free(syms->items[best_i]);
    free(syms->items[best_i + 1]);
    syms->items[best_i] = merged;

    // delete best_i+1 by shifting
    for (int j = best_i + 1; j + 1 < syms->n; j++) syms->items[j] = syms->items[j + 1];
    syms->n--;
    if (syms->n <= 1) break;
  }
}

int *tokenizer_encode(const Tokenizer *t, const char *text, int *out_n) {
  // Convert UTF-8 bytes -> GPT-2 byte encoder "unicode" bytes (still stored as UTF-8).
  const unsigned char *p = (const unsigned char *)text;
  StrVec syms = {0};

  while (*p) {
    unsigned char b = *p++;
    unsigned short cp = t->byte_to_u16[b];

    // cp < 512; encode cp into UTF-8
    char tmp[4];
    int tn = 0;
    if (cp <= 0x7F) tmp[tn++] = (char)cp;
    else if (cp <= 0x7FF) {
      tmp[tn++] = (char)(0xC0 | (cp >> 6));
      tmp[tn++] = (char)(0x80 | (cp & 0x3F));
    } else {
      tmp[tn++] = (char)(0xE0 | (cp >> 12));
      tmp[tn++] = (char)(0x80 | ((cp >> 6) & 0x3F));
      tmp[tn++] = (char)(0x80 | (cp & 0x3F));
    }
    tmp[tn] = 0;
    sv_push(&syms, xstrdup(tmp));
  }

  bpe_apply(t, &syms);

  int cap = syms.n ? syms.n : 1;
  int *ids = (int *)xmalloc((size_t)cap * sizeof(int));
  int n = 0;

  for (int i = 0; i < syms.n; i++) {
    int id = vocab_lookup(t, syms.items[i]);
    if (id < 0) {
      fprintf(stderr, "error: tokenizer missing token in vocab (len=%zu)\n", strlen(syms.items[i]));
      exit(1);
    }
    ids[n++] = id;
  }

  sv_free(&syms);
  *out_n = n;
  return ids;
}

static void append_bytes(char **buf, size_t *n, size_t *cap, const unsigned char *src, size_t srcn) {
  if (*n + srcn + 1 > *cap) {
    while (*n + srcn + 1 > *cap) *cap = (*cap ? *cap * 2 : 256);
    *buf = (char *)realloc(*buf, *cap);
  }
  memcpy(*buf + *n, src, srcn);
  *n += srcn;
  (*buf)[*n] = 0;
}

// We need reverse vocab: id -> token string. Building a full array is simplest.
// Since model vocab might be larger than tokenizer vocab, we only build up to max id seen in tokenizer.
static char **build_id_to_token(const Tokenizer *t, int *out_max_id) {
  int max_id = -1;
  for (int i = 0; i < t->vocab_n; i++) if (t->vocab[i].id > max_id) max_id = t->vocab[i].id;
  char **id2tok = (char **)xmalloc((size_t)(max_id + 1) * sizeof(char *));
  for (int i = 0; i <= max_id; i++) id2tok[i] = NULL;
  for (int i = 0; i < t->vocab_n; i++) id2tok[t->vocab[i].id] = t->vocab[i].s;
  *out_max_id = max_id;
  return id2tok;
}

char *tokenizer_decode(const Tokenizer *t, const int *ids, int n) {
  int max_id = 0;
  char **id2tok = build_id_to_token(t, &max_id);

  // Concatenate token strings -> "byte-encoded" UTF-8, then map back to raw bytes.
  // We'll decode UTF-8 codepoints (BMP) and map through inverse byte encoder.
  size_t cap = 256, len = 0;
  char *out = (char *)xmalloc(cap);
  out[0] = 0;

  // First build intermediate byte-encoded stream
  size_t icap = 256, ilen = 0;
  char *inter = (char *)xmalloc(icap);
  inter[0] = 0;

  for (int i = 0; i < n; i++) {
    int id = ids[i];
    if (id < 0 || id > max_id || !id2tok[id]) continue; // skip unknown/special
    const char *s = id2tok[id];
    append_bytes(&inter, &ilen, &icap, (const unsigned char *)s, strlen(s));
  }

  // Decode UTF-8 codepoints from inter and map to bytes
  const unsigned char *p = (const unsigned char *)inter;
  while (*p) {
    unsigned int cp = 0;
    if ((*p & 0x80) == 0) {
      cp = *p++;
    } else if ((*p & 0xE0) == 0xC0 && (p[1] & 0xC0) == 0x80) {
      cp = ((p[0] & 0x1F) << 6) | (p[1] & 0x3F);
      p += 2;
    } else if ((*p & 0xF0) == 0xE0 && (p[1] & 0xC0) == 0x80 && (p[2] & 0xC0) == 0x80) {
      cp = ((p[0] & 0x0F) << 12) | ((p[1] & 0x3F) << 6) | (p[2] & 0x3F);
      p += 3;
    } else {
      // invalid; skip one byte
      p++;
      continue;
    }

    int b = u16_to_byte_slow(t, (unsigned short)cp);
    if (b < 0) continue;

    unsigned char ch = (unsigned char)b;
    append_bytes(&out, &len, &cap, &ch, 1);
  }

  free(inter);
  free(id2tok);
  return out;
}
