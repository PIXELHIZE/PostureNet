export type BrowserNotificationPermission = NotificationPermission | 'unsupported';
export const POSTURE_REMINDER = '머리 위치를 한 번 확인해 보세요.';

export function readNotificationPermission(): BrowserNotificationPermission {
  return typeof Notification === 'undefined' ? 'unsupported' : Notification.permission;
}

let registration: Promise<ServiceWorkerRegistration | null> | undefined;
export function prepareNotifications() {
  if (!('serviceWorker' in navigator)) return Promise.resolve(null);
  registration ??= navigator.serviceWorker.register('/posture-notifications.js').catch(() => {
    registration = undefined;
    return null;
  });
  return registration;
}

export async function showPostureNotification(isCurrent: () => boolean): Promise<void> {
  const options = { body: POSTURE_REMINDER, icon: '/favicon.svg', tag: 'posture-reminder', renotify: true };
  const serviceWorker = await prepareNotifications();
  if (!isCurrent()) return;
  if (serviceWorker?.active) {
    try {
      await serviceWorker.showNotification('자세 확인', options);
      return;
    } catch { /* Fall back to the desktop Notifications API. */ }
  }
  if (!isCurrent()) return;
  const notification = new Notification('자세 확인', options);
  notification.onclick = () => {
    window.focus();
    notification.close();
  };
}
