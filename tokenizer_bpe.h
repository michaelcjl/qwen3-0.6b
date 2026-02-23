#ifndef TOKENIZER_BPE_H
#define TOKENIZER_BPE_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Tokenizer Tokenizer;

// Load a HF-style tokenizer.json (BPE). Minimal fields used:
// - model.vocab (object: token string -> id)
// - model.merges (array of strings: "a b")
Tokenizer *tokenizer_load(const char *tokenizer_json_path);

// Free tokenizer resources
void tokenizer_free(Tokenizer *t);

// Encode UTF-8 text into token ids.
// Returns heap-allocated int array; caller must free() it.
// out_n receives number of tokens.
int *tokenizer_encode(const Tokenizer *t, const char *text, int *out_n);

// Decode token ids into UTF-8 text.
// Returns heap-allocated char*; caller must free() it.
char *tokenizer_decode(const Tokenizer *t, const int *ids, int n);

#ifdef __cplusplus
}
#endif

#endif // TOKENIZER_BPE_H
