extern void abort(void);
extern int __VERIFIER_nondet_int(void);
void reach_error(void)
{
  __ESBMC_assert(0, "reach_error");
}
/* The switch opens check_parity with a LOCATION instruction. */
void check_parity(unsigned int v)
{
  switch (v % 2)
  {
  case 0:
    break;
  default:
    reach_error();
    abort();
  }
}
int main(void)
{
  unsigned int x = 0;
  while (__VERIFIER_nondet_int())
    x += 2;
  check_parity(x);
  return 0;
}
