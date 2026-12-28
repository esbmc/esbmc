/* esbmc/esbmc#13209: the forward condition fails at k = 1 to 3 and closes at
   k = 4, so only then are the bound checks proved. */
int a[4];

int rd(int i)
{
  return a[i];
}

int main(void)
{
  rd(0);
  for (int i = 0; i < 3; i++)
    rd(i);
  return 0;
}
