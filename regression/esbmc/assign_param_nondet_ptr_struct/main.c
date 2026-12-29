struct S
{
  int a;
};

void foo(struct S *p)
{
  if (p)
    p->a = 1;
}

int main()
{
  struct S s;
  foo(&s);
}
