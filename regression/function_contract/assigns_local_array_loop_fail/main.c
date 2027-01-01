int table[4];
int seen;

int sum(void)
{
  __ESBMC_assigns(seen, table[0]);
  __ESBMC_ensures(__ESBMC_return_value == 3);
  int squares[3], total = 0;
  for (int i = 0; i < 3; i++)
    squares[i] = i;
  for (int i = 0; i < 3; i++)
    total += squares[i];
  for (int i = 0; i < 4; i++)
    table[i] = i;
  seen = 1;
  return total;
}

int main(void)
{
  return sum();
}
