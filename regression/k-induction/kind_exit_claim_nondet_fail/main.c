extern int __VERIFIER_nondet_int(void);
int main(void)
{
  unsigned int x = 0;
  while (__VERIFIER_nondet_int())
    x += 3;
  __ESBMC_assert(!(x % 2), "x stays even");
  return 0;
}
