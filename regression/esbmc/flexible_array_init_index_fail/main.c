struct table
{
  int n;
  short d[];
};
static struct table g = {3, {1, 2, 3}};

int main(void)
{
  return g.d[3];
}
