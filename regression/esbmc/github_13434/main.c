// Entered at L the loop runs 10 times, not the 3 its initialiser gives.
int nondet_int(void);

int main(void)
{
  int i, n = 0, entered = 0;
  if (nondet_int())
  {
    i = -7;
    entered = 1;
    goto L;
  }
  i = 0;
L:
  while (i < 3)
  {
    n++;
    i++;
  }
  __ESBMC_assert(n == (entered ? 10 : 3), "iterations match the entry taken");
  return 0;
}
