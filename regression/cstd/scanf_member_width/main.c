#include <stdio.h>

struct record
{
  char name[100];
  int id;
};

int main()
{
  struct record r;
  scanf("%99s %10d", r.name, &r.id);
  return 0;
}
