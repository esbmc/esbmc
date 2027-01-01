int main(void)
{
  unsigned x = 0;
  do
  {
    x += 2;
    __ESBMC_assert(x != 40, "forty");
  } while (x < 40);
}
