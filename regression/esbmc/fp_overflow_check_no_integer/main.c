/* --fp-overflow-check leaves integer arithmetic unchecked. */
int nondet_int();
int main(void)
{
  int a = nondet_int(), b = nondet_int();
  int c = a + b;
  return c;
}
