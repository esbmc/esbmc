extern _Bool __VERIFIER_nondet_bool(void);
int a[4];
int main(void)
{
  unsigned int x = 0;
  while (__VERIFIER_nondet_bool())
    x += 4;
  // The bounds checks inserted before P must not split its restated copy.
  __ESBMC_assert(a[x % 4] == 0, "P");
  return 0;
}
