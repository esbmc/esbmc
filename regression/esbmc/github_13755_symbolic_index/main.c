#include <stdlib.h>

extern unsigned __VERIFIER_nondet_uint(void);

struct entry
{
  int tag;
  int *block;
};

void **untyped;
void **typed;
void **zeroed;
struct entry *entries;

int main(void)
{
  unsigned n = __VERIFIER_nondet_uint();
  unsigned k = __VERIFIER_nondet_uint();
  if (n < 1 || n > 1000 || k >= n)
    return 0;

  untyped = malloc((n + 1) * sizeof(*untyped));
  typed = malloc(n * sizeof(*typed));
  zeroed = calloc(n, sizeof(*zeroed));
  entries = malloc((n + 1) * sizeof(*entries));
  if (!untyped || !typed || !zeroed || !entries)
    return 0;

  untyped[n] = malloc(8);
  typed[n - 1] = malloc(8);
  zeroed[n - 1] = malloc(8);
  entries[n].block = malloc(sizeof(int));
  untyped[k] = 0;
  return 0;
}
