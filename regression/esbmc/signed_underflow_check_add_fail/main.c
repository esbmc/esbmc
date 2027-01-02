/* a + b below INT_MIN is reported by --signed-underflow-check. */
int nondet_int();
int main(void)
{
  int a = nondet_int(), b = nondet_int();
  int c = a + b;
  return c;
}
