void *memcpy(void *, const void *, unsigned long);
void *memmove(void *, const void *, unsigned long);
void *memset(void *, int, unsigned long);

// goto-cc github_12638.c -o github_12638.goto
// goto-instrument --dfcc main --enforce-contract copy github_12638.goto github_12638.goto
void copy(char *dst, const char *src, unsigned long n)
  __CPROVER_requires(n > 0 && n < 3)
  __CPROVER_requires(__CPROVER_is_fresh(dst, n) && __CPROVER_is_fresh(src, n))
  __CPROVER_assigns(__CPROVER_object_upto(dst, n))
{
  memset(dst, 7, n);
  __CPROVER_assert(dst[n - 1] == 7, "memset set");
  memcpy(dst, src, n);
  __CPROVER_assert(dst[n - 1] == src[n - 1], "memcpy copied");
  memmove(dst, src, n);
  __CPROVER_assert(dst[0] == src[0], "memmove moved");
}

int main(void)
{
  char *dst, *src;
  unsigned long n;
  copy(dst, src, n);
  return 0;
}
