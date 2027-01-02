#include <stdio.h>

struct record
{
  char name[100];
  int id;
};

int main()
{
  struct record r;
  /* %11d is wider than a 32-bit int takes; the check used to skip a struct. */
  scanf("%99s %11d", r.name, &r.id);
  return 0;
}
