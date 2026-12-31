/* With --function h the contract is checked on its own, and fails. */
int h(int x)
{
  __ESBMC_ensures(__ESBMC_return_value == 0);
  return x;
}

int main(void)
{
  return 0;
}
