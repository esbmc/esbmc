int nondet_int();
int main()
{
  int i = 0, s = 0;
  while (nondet_int())
  {
    s += i;
    i++;
    if (nondet_int())
      break;
  }
  __ESBMC_assert(i >= 0, "");
  return 0;
}
