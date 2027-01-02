/* Every operation here can only exceed INT_MAX, never go below INT_MIN, so
 * --signed-underflow-check passes while --overflow-check would fail. */
int nondet_int();
int main(void)
{
  int a = nondet_int(), b = nondet_int();
  int r = 0;
  if (a >= 0 && b >= 0)
    r += a + b;
  if (a >= 0 && b <= 0)
    r = a - b;
  if ((a > 0 && b > 0) || (a < 0 && b < 0))
    r = a * b;
  r = -a;
  if (b != 0)
    r = a / b;
  return r;
}
