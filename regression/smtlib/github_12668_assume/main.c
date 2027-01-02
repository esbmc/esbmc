/* A probe during symex must not close the smtlib solver's pipe. */
int nondet_int();
int main()
{
  int x = nondet_int();
  if (x > 0)
    x = x - 1;
  __ESBMC_assert(x >= -1 || x < 0, "holds");
  return 0;
}
