// The jump into the body starts the loop at -7: it runs 10 times, not 3.
int nondet_int(void);

int main(void)
{
  int i, n = 0;
  if (nondet_int())
  {
    i = -7;
    goto M;
  }
  i = 0;
  while (i < 3)
  {
  M:
    n++;
    i++;
  }
  __ESBMC_assert(n != 10, "entered at M the loop runs 10 times");
  return 0;
}
