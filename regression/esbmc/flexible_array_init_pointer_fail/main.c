struct table
{
  int n;
  int d[];
};
static struct table g = {2, {1, 2}};

int main(void)
{
  const struct table *t = &g;
  return t->d[2];
}
