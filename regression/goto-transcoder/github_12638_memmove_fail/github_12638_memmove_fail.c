void *memmove(void *, const void *, unsigned long);

// goto-cc github_12638_memmove_fail.c -o github_12638_memmove_fail.goto
// goto-instrument --dfcc main --enforce-contract copy github_12638_memmove_fail.goto github_12638_memmove_fail.goto
void copy(char *dst, const char *src, unsigned long n)
  __CPROVER_requires(n > 0 && n < 4)
  __CPROVER_requires(__CPROVER_is_fresh(dst, n) && __CPROVER_is_fresh(src, n))
  __CPROVER_assigns(__CPROVER_object_upto(src, n)) // wrong: copy writes dst
{
  memmove(dst, src, n);
}

int main(void)
{
  char *dst, *src;
  unsigned long n;
  copy(dst, src, n);
  return 0;
}
