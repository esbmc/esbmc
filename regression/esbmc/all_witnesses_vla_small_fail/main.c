/* Elements past the end of a are not inputs. */
int nondet_int();
int main(void)
{
  int n = nondet_int();
  __ESBMC_assume(n == 3 || n == 4);
  char a[n];
  __ESBMC_assert(a[2] != 5, "small");
  return 0;
}
