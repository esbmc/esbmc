extern int __VERIFIER_nondet_int(void);
/* The restated claim reports as the original: two properties, not three. */
int main(void)
{
  unsigned int x = 0, y = 0;
  while (__VERIFIER_nondet_int())
    x += 2;
  __ESBMC_assert(y == 0, "after loop");
  return 0;
}
