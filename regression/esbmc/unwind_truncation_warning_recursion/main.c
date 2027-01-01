/* The assumption that cuts a recursion at the bound drops paths too: f(5) is
   never reached. */
int f(int n)
{
  __ESBMC_assert(n != 5, "n is not 5");
  return n == 9 ? 0 : f(n + 1);
}
int main(void)
{
  return f(0);
}
