int main()
{
  unsigned i = nondet_uint();
  __ESBMC_loop_decreases(i);
  while (i > 0)
    i--;
  return 0;
}
