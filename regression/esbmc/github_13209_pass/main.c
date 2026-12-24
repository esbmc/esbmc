/* The forward condition closes at k = 4, which proves the checks that symex
   discharged in it. */
int a[4];

int rd(int i)
{
  return a[i];
}

int main(void)
{
  rd(0);
  for (int i = 0; i < 3; i++)
    rd(i + 1);
  return 0;
}
