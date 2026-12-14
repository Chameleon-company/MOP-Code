const nextJest = require('next/jest');

const createJestConfig = nextJest({
  dir: './',
});

module.exports = createJestConfig({
  setupFilesAfterEnv: ['@testing-library/jest-dom'],

  moduleNameMapper: {
    '^\\./src/(.*)$': '<rootDir>/src/$1',
    '^@/(.*)$': '<rootDir>/src/$1',
  },

  testMatch: [
    '**/src/__tests__/**/*.(test|spec).(ts|tsx|js|jsx)',
  ],
});