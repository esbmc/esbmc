extern _Bool __VERIFIER_nondet_bool(void);
extern void abort(void);
void reach_error(void)
{
  __ESBMC_assert(0, "reach_error");
}
// The jump to an empty label leaves a SKIP before END_FUNCTION.
void check(int c)
{
  if (c)
    goto out;
  reach_error();
  abort();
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
