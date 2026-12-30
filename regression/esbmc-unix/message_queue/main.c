#include <assert.h>
#include <sys/msg.h>

struct note
{
  long type;
  char text[8];
};

int main()
{
  struct note note = {0, "hello"};
  int queue = msgget(IPC_PRIVATE, IPC_CREAT | 0600);
  assert(queue >= -1);
  // The type of a message is at least 1.
  assert(msgsnd(queue, &note, sizeof(note.text), 0) == -1);
  long received = msgrcv(queue, &note, sizeof(note.text), 3, 0);
  assert(received >= -1 && received <= 8);
  if (received >= 0)
    assert(note.type == 3);
  if (msgrcv(queue, &note, sizeof(note.text), -2, 0) >= 0)
    assert(note.type == 1 || note.type == 2);
}
