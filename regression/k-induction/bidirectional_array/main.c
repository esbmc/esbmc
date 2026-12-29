static unsigned initial(void)
{
  unsigned values[2];
  unsigned i = 0;
  do
  {
    values[i] = i;
    ++i;
  } while (i < 2);
  return values[0];
}

int main(void)
{
  unsigned x = initial();
  do
  {
    ++x;
    __ESBMC_assert(x != 5, "five");
  } while (x < LIMIT);
}
