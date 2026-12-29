struct s
{
  long b;
  long a;
};

struct list
{
  struct s item;
  struct list *next;
};

int first_of_other(void)
{
  struct s x = {2, 3};
  struct list l = {x, &l};
  return l.next->item.a + l.next->item.b;
}
