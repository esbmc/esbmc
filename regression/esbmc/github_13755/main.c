#include <stdint.h>
#include <stdlib.h>

uintptr_t whole;
struct
{
  int tag;
  uintptr_t block;
} member;
intptr_t slots[2];

int main(void)
{
  whole = (uintptr_t)malloc(4);
  member.block = (uintptr_t)malloc(4);
  slots[1] = (intptr_t)malloc(4);
  int **chain = malloc(sizeof(int *));
  if (!chain)
    return 0;
  *chain = malloc(sizeof(int));
  slots[0] = (intptr_t)chain;
  return 0;
}
