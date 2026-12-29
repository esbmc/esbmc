int nondet_int(void);

int main()
{
  int x = nondet_int();
  if (x > 5)
    __ESBMC_assert(x < 3, "reachable");
  return 0;
}
