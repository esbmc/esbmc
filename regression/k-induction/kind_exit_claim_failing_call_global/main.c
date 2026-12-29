extern _Bool __VERIFIER_nondet_bool(void);
int g;
int fail(void)
{
  __ESBMC_assert(0, "fail");
  return 1;
}
// A call that always fails may store its result anywhere.
void check(int c)
{
  if (c)
    goto out;
  g = fail();
out:;
}
int main(void)
{
  unsigned int x = 0;
  while (__VERIFIER_nondet_bool())
    x += 4;
  check(x % 4 == 0);
  return 0;
}
