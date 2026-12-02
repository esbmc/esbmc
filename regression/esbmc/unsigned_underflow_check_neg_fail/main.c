/* Negating a nonzero unsigned value wraps below zero. */
unsigned nondet_uint();
int main(void)
{
  unsigned a = nondet_uint();
  unsigned c = -a;
  return (int)c;
}
