int nondet_int(void);

int main()
{
  int x = nondet_int();
  if (x > 5)
  {
    if (x < 3)
      __ESBMC_assert(0, "unreachable");
  }
  return 0;
}
