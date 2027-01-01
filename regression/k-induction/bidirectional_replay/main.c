int main(void)
{
  unsigned x = 0;
  do
  {
    x += 2;
    __ESBMC_assert(x != 39, "odd state");
  } while (x < 40);
}
