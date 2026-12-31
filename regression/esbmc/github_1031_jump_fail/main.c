// #1031: the jump skips the only assignment of the bound, so the bound is
// not always 10 at the loop.
_Bool nondet_bool(void);

int main()
{
  int N;
  int n = 0;
  if (nondet_bool())
    goto loop;
  N = 10;
loop:
  for (int i = 0; i < N; i++)
    n++;
  __ESBMC_assert(n == 10, "the loop ran 10 times");
  return 0;
}
