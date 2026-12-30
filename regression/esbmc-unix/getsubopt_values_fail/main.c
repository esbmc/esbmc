#define _XOPEN_SOURCE 700
#include <assert.h>
#include <stdlib.h>
#include <unistd.h>

int main()
{
  char *const names[] = {"ro", 0};
  char text[] = "ro,rw";
  char *list = text;
  char *value;
  getsubopt(&list, names, &value);
  assert(list == text);
}
