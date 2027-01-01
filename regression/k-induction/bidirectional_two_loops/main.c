int main(void)
{
  unsigned x = 0;
  do
  {
    ++x;
    __ESBMC_assert(x != 5, "five");
  } while (x < 4);
  do
  {
    ++x;
    __ESBMC_assert(x != 10, "ten");
  } while (x < LIMIT);
}
