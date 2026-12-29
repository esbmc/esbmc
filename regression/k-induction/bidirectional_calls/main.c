static void count(unsigned limit)
{
  unsigned x = 0;
  do
  {
    ++x;
    __ESBMC_assert(x != 5, "five");
  } while (x < limit);
}

int main(void)
{
  count(1);
  count(LIMIT);
}
