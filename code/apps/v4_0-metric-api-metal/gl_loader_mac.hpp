#pragma once
// Minimal OpenGL 4.1 Core loader for macOS (no GL 4.6 DSA).
#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#include <OpenGL/gl3.h>

namespace gl {
inline bool load() { return glGetString(GL_VERSION) != nullptr; }
inline const GLubyte* GetString(GLenum name) { return glGetString(name); }
inline void GenFramebuffers(GLsizei n, GLuint* fbos) { glGenFramebuffers(n, fbos); }
inline void BindFramebuffer(GLenum target, GLuint fbo) { glBindFramebuffer(target, fbo); }
inline void GenTextures(GLsizei n, GLuint* texs) { glGenTextures(n, texs); }
inline void DeleteTextures(GLsizei n, const GLuint* texs) { glDeleteTextures(n, texs); }
inline void BindTexture(GLenum target, GLuint tex) { glBindTexture(target, tex); }
inline void TexImage2D(GLenum target, GLint level, GLint internalformat, GLsizei w, GLsizei h, GLint border, GLenum format, GLenum type, const void* data) {
  glTexImage2D(target, level, internalformat, w, h, border, format, type, data);
}
inline void TexSubImage2D(GLenum target, GLint level, GLint xoffset, GLint yoffset, GLsizei w, GLsizei h, GLenum format, GLenum type, const void* data) {
  glTexSubImage2D(target, level, xoffset, yoffset, w, h, format, type, data);
}
inline void TexParameteri(GLenum target, GLenum pname, GLint param) { glTexParameteri(target, pname, param); }
inline void FramebufferTexture2D(GLenum target, GLenum attachment, GLenum textarget, GLuint tex, GLint level) {
  glFramebufferTexture2D(target, attachment, textarget, tex, level);
}
inline void BlitFramebuffer(GLint sx0, GLint sy0, GLint sx1, GLint sy1, GLint dx0, GLint dy0, GLint dx1, GLint dy1, GLbitfield mask, GLenum filter) {
  glBlitFramebuffer(sx0, sy0, sx1, sy1, dx0, dy0, dx1, dy1, mask, filter);
}
// Direct-state-access calls of the GL 4.5 code path of main.cpp, emulated with the GL 4.1 bind-to-edit equivalents (the texture/framebuffer state is only touched here).
inline void CreateFramebuffers(GLsizei n, GLuint* fbos) { glGenFramebuffers(n, fbos); }
inline void CreateTextures(GLenum, GLsizei n, GLuint* texs) { glGenTextures(n, texs); }
inline void TextureStorage2D(GLuint tex, GLsizei, GLenum internalformat, GLsizei w, GLsizei h) {
  glBindTexture(GL_TEXTURE_2D, tex);
  glTexImage2D(GL_TEXTURE_2D, 0, GLint(internalformat), w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);  // the default mipmap filter would leave the texture incomplete
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
}
inline void NamedFramebufferTexture(GLuint fbo, GLenum attachment, GLuint tex, GLint level) {
  glBindFramebuffer(GL_FRAMEBUFFER, fbo);
  glFramebufferTexture2D(GL_FRAMEBUFFER, attachment, GL_TEXTURE_2D, tex, level);
}
inline void BlitNamedFramebuffer(GLuint src, GLuint dst, GLint sx0, GLint sy0, GLint sx1, GLint sy1, GLint dx0, GLint dy0, GLint dx1, GLint dy1, GLbitfield mask, GLenum filter) {
  glBindFramebuffer(GL_READ_FRAMEBUFFER, src);
  glBindFramebuffer(GL_DRAW_FRAMEBUFFER, dst);
  glBlitFramebuffer(sx0, sy0, sx1, sy1, dx0, dy0, dx1, dy1, mask, filter);
}
}  // namespace gl
