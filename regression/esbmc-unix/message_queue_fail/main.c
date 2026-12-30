#include <assert.h>
#include <sys/msg.h>

struct note
{
  long type;
  char text[8];
};

int main()
{
  struct note note = {1, "hello"};
  if (msgrcv(0, &note, sizeof(note.text), 0, 0) > 0)
    assert(note.text[0] == 'h');
}
