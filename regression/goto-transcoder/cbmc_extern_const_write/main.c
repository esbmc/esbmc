extern const int g;
int main(void)
{
  *(int *)&g = 4;
  __CPROVER_assert(g == 4, "g holds the written value");
  return 0;
}
