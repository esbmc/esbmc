// Entered at L the loop runs 10 times, not the 3 its initialiser gives.
int nondet_int(void);

int main(void)
{
  int i, n = 0;
  if (nondet_int())
  {
    i = -7;
    goto L;
  }
  i = 0;
L:
  while (i < 3)
  {
    n++;
    i++;
  }
  __ESBMC_assert(n != 10, "the second entry runs the loop 10 times");
  return 0;
}
