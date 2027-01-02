/* --ub-shift-check covers shifts only: a signed add overflow is not its claim. */
int nondet_int();
int main(void)
{
  int a = nondet_int(), b = nondet_int();
  int c = a + b;
  return c;
}
