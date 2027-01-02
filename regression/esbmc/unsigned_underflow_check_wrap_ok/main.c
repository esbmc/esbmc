/* Wrapping above UINT_MAX (hash-style arithmetic) is not an underflow, and a
 * guarded subtraction cannot go below zero. Signed overflow is not checked. */
unsigned nondet_uint();
int nondet_int();
int main(void)
{
  unsigned a = nondet_uint(), b = nondet_uint();
  unsigned h = a * 31u + b;
  if (a >= b)
    h ^= a - b;
  int x = nondet_int();
  int y = x + x;
  return (int)h + y;
}
