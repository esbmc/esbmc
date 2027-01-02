/* a - b with b > a wraps below zero. */
unsigned nondet_uint();
int main(void)
{
  unsigned a = nondet_uint(), b = nondet_uint();
  unsigned c = a - b;
  return (int)c;
}
