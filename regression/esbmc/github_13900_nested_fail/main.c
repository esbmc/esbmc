/* Entered with n == 3 by the direct call, and with n == 7 from h. */
void f(int n)
{
  __ESBMC_assert(n == 3, "n is 3");
}

void h(void (*callback)(int))
{
  callback(7);
}

int main(void)
{
  f(3);
  h(f);
  return 0;
}
