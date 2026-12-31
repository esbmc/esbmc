// The back edge is conditional: with c == 0 the loop runs once, not 3 times.
int nondet_int(void);

int main(void)
{
  int n = 0, c = nondet_int();
  int i = 0;
  do
  {
    if (!(i < 3))
      break;
    n++;
    i++;
  } while (c);
  __ESBMC_assert(n == 3, "the loop may stop after one iteration");
  return 0;
}
